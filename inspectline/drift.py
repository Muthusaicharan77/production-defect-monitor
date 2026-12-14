"""Simulated input shifts and a window drift monitor (spec T7).

The monitor compares the mean of a 20-image window against the clean training reference on two
inspectable distances: standardized luminance statistics and the mean encoder embedding. Each
distance is scaled by its median over 500 clean validation windows; the score is their maximum.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np

CONDITIONS = ("clean", "bright", "blur", "noise", "contrast")
WINDOW = 20
VAL_WINDOWS = 500
STD_FLOOR = 0.005
SCALE_FLOOR = 1e-6


def _to_uint8(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x), 0, 255).astype(np.uint8)


def perturb(rgb: np.ndarray, condition: str, image_id: str) -> np.ndarray:
    """Apply one simulated shift to native RGB uint8 (before model preprocessing)."""
    if condition == "clean":
        return rgb.copy()
    if condition == "bright":
        return _to_uint8(rgb.astype(np.float64) + 40)
    if condition == "blur":
        return cv2.GaussianBlur(rgb, (9, 9), 2)
    if condition == "noise":
        seed = int.from_bytes(hashlib.sha256(f"77:{image_id}".encode()).digest()[:8], "big")
        rng = np.random.Generator(np.random.PCG64(seed))
        return _to_uint8(rgb.astype(np.float64) + rng.normal(0.0, 12.0, rgb.shape))
    if condition == "contrast":
        return _to_uint8(128 + 0.6 * (rgb.astype(np.float64) - 128))
    raise ValueError(f"unknown condition {condition!r}")


def luminance_stats(rgb: np.ndarray) -> np.ndarray:
    """Mean, population std and mean |horizontal difference| of gray on the 256x256 grid."""
    if rgb.shape[:2] != (256, 256):
        rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    return np.array([g.mean(), g.std(), np.abs(np.diff(g, axis=1)).mean()], np.float64)


def _raw_distances(ref: dict, stats: np.ndarray, emb: np.ndarray) -> tuple[float, float]:
    z = (stats.mean(axis=0) - np.asarray(ref["stats_mean"])) / np.asarray(ref["stats_std"])
    d_s = float(np.linalg.norm(z))
    d_e = float(np.linalg.norm(emb.mean(axis=0) - np.asarray(ref["emb_mean"])))
    return d_s, d_e


def _stack(rows: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    return (np.array([r["stats"] for r in rows], np.float64),
            np.array([r["embedding"] for r in rows], np.float64))


def fit_reference(train: list[dict], val: list[dict]) -> dict:
    """Reference for one category and model: rows carry 'id', 'stats' (3,) and 'embedding' (512,)."""
    ts, te = _stack(train)
    ref = {
        "stats_mean": ts.mean(axis=0).tolist(),
        "stats_std": np.maximum(ts.std(axis=0), STD_FLOOR).tolist(),
        "emb_mean": te.mean(axis=0).tolist(),
    }
    val = sorted(val, key=lambda r: r["id"])
    vs, ve = _stack(val)
    rng = np.random.Generator(np.random.PCG64(43))
    d = np.empty((VAL_WINDOWS, 2))
    for k in range(VAL_WINDOWS):
        idx = rng.choice(len(val), size=WINDOW, replace=False)
        d[k] = _raw_distances(ref, vs[idx], ve[idx])
    scales = np.maximum(np.median(d, axis=0), SCALE_FLOOR)
    combined = np.max(d / scales, axis=1)
    ref.update(
        stats_scale=float(scales[0]),
        emb_scale=float(scales[1]),
        threshold=float(np.percentile(combined, 95, method="higher")),
        val_windows=VAL_WINDOWS,
        window=WINDOW,
    )
    return ref


def score_window(reference: dict, rows: list[dict]) -> dict:
    """Score one window (the caller passes the latest rows of one category and model)."""
    out = {"count": len(rows), "stats_distance": None, "embedding_distance": None, "score": None,
           "threshold": reference["threshold"], "alert": False}
    if len(rows) < WINDOW:
        return out
    d_s, d_e = _raw_distances(reference, *_stack(rows))
    s = d_s / reference["stats_scale"]
    e = d_e / reference["emb_scale"]
    score = max(s, e)
    out.update(stats_distance=s, embedding_distance=e, score=score, alert=bool(score > reference["threshold"]))
    return out
