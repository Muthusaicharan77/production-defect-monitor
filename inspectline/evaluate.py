"""Frozen scoring rules, nearest-normal baseline, assessment and aggregate reports (spec T6, T7).

Thresholds come from train and validation data only and are written to bundle.json before any
official test image is scored.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from sklearn.metrics import roc_auc_score

from . import data as D
from . import drift
from .drift import CONDITIONS

TOP_K = 656
CUTOFFS = [round(0.1 * k, 1) for k in range(1, 10)]
N_BOOT = 2000
N_WINDOWS = 100


# ---------------------------------------------------------------- scoring rules

def image_score(prob: np.ndarray) -> float:
    flat = np.asarray(prob, np.float64).ravel()
    return float(np.partition(flat, flat.size - TOP_K)[-TOP_K:].mean())


def fit_image_threshold(val_scores) -> float:
    return float(np.percentile(np.asarray(val_scores, np.float64), 95, method="higher"))


def dice_iou(tp: int, fp: int, fn: int) -> tuple[float, float]:
    if tp + fp + fn == 0:
        return 1.0, 1.0
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fp + fn)


def tune_pixel_cutoff(probs, masks) -> float:
    """Mean Dice over synthetic positives on the model grid; ties go to the higher cutoff."""
    best, best_c = -1.0, None
    for c in CUTOFFS:
        ds = []
        for p, m in zip(probs, masks):
            pred = p >= c
            tp = int((pred & m).sum())
            ds.append(dice_iou(tp, int((pred & ~m).sum()), int((~pred & m).sum()))[0])
        score = float(np.mean(ds))
        if score >= best:
            best, best_c = score, c
    return best_c


def native_counts(prob256: np.ndarray, mask_native: np.ndarray, cutoff: float) -> tuple[int, int, int]:
    h, w = mask_native.shape
    p = prob256 if prob256.shape == (h, w) else cv2.resize(prob256, (w, h), interpolation=cv2.INTER_LINEAR)
    pred = p >= cutoff
    m = mask_native.astype(bool)
    return int((pred & m).sum()), int((pred & ~m).sum()), int((~pred & m).sum())


def baseline_vectors(rgbs) -> np.ndarray:
    return np.stack([
        cv2.resize(r, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float64).ravel() / 255.0
        for r in rgbs
    ])


def nearest_normal(train_vecs: np.ndarray, q: np.ndarray) -> float:
    return float(np.abs(np.asarray(train_vecs) - np.asarray(q)[None]).mean(axis=1).min())


def auroc(y, s) -> float:
    return float(roc_auc_score(np.asarray(y, int), np.asarray(s, np.float64)))


# ---------------------------------------------------------------- assessment

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_model(path: Path, device: str):
    import torch

    from .model import build_model, load_checkpoint

    net = build_model(pretrained=False)
    net.load_state_dict(load_checkpoint(path, "cpu"))
    return net.to(torch.device("cuda:0" if device == "cuda" else "cpu")).eval()


def _row(r, condition, score, base, counts, stats, emb) -> dict:
    return {
        "id": r["id"], "category": r["category"], "split": r["split"], "condition": condition,
        "defect": r["defect"], "image_score": round(score, 8), "baseline_score": round(base, 8),
        "tp": counts[0], "fp": counts[1], "fn": counts[2],
        "stats": [round(float(x), 8) for x in stats], "embedding": [round(float(x), 6) for x in emb],
    }


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def assess(data: Path, run: Path, device: str) -> dict:
    from .model import predict, resize256, synthesize

    data, run = Path(data), Path(run)
    train_rows = D.load_rows(data / "train.csv")
    test_rows = D.load_rows(data / "test.csv")
    cats = [c for c in D.CATEGORIES if any(r["category"] == c for r in train_rows)]

    # phase 1: freeze every threshold from train and val only
    bundle = {"conditions": list(CONDITIONS), "categories": {}}
    keep = {}
    out_rows = []
    for cat in cats:
        ckpt = run / cat / "best.pt"
        net = load_model(ckpt, device)
        tr = sorted((r for r in train_rows if r["category"] == cat and r["split"] == "train"), key=lambda r: r["id"])
        va = sorted((r for r in train_rows if r["category"] == cat and r["split"] == "val"), key=lambda r: r["id"])
        tr_rgb = [D.read_sample(data, r)[0] for r in tr]
        tr_vecs = baseline_vectors(tr_rgb)
        ref_train = []
        for r, rgb in zip(tr, tr_rgb):
            _, emb = predict(net, rgb)
            ref_train.append({"id": r["id"], "stats": drift.luminance_stats(rgb), "embedding": emb})
        ref_val, val_scores, synth_probs, synth_masks, pending = [], [], [], [], []
        va_256 = [resize256(D.read_sample(data, r)[0]) for r in va]
        for k, (r, rgb) in enumerate(zip(va, va_256)):
            rgb_native, mask = D.read_sample(data, r)
            prob, emb = predict(net, rgb_native)
            s = image_score(prob)
            st = drift.luminance_stats(rgb_native)
            val_scores.append(s)
            ref_val.append({"id": r["id"], "stats": st, "embedding": emb})
            base = nearest_normal(tr_vecs, baseline_vectors([rgb_native])[0])
            pending.append((r, s, base, prob, mask, st, emb))
            alt, m = synthesize(rgb, va_256[(k + 1) % len(va_256)], 0, r["id"])
            synth_probs.append(predict(net, alt)[0])
            synth_masks.append(m)
        cutoff = tune_pixel_cutoff(synth_probs, synth_masks)
        for r, s, base, prob, mask, st, emb in pending:  # val normals: false positives at the frozen cutoff
            out_rows.append(_row(r, "clean", s, base, native_counts(prob, mask, cutoff), st, emb))
        bundle["categories"][cat] = {
            "checkpoint": f"{cat}/best.pt",
            "sha256": _sha256(ckpt),
            "image_threshold": fit_image_threshold(val_scores),
            "pixel_cutoff": cutoff,
            "drift": drift.fit_reference(ref_train, ref_val),
        }
        keep[cat] = tr_vecs
    _write_json(run / "bundle.json", bundle)

    # phase 2: score the official test set under every condition
    for cat in cats:
        net = load_model(run / cat / "best.pt", device)
        cutoff = bundle["categories"][cat]["pixel_cutoff"]
        for r in sorted((r for r in test_rows if r["category"] == cat), key=lambda r: r["id"]):
            rgb, mask = D.read_sample(data, r)
            for cond in CONDITIONS:
                x = drift.perturb(rgb, cond, r["id"])
                prob, emb = predict(net, x)
                out_rows.append(_row(r, cond, image_score(prob),
                                     nearest_normal(keep[cat], baseline_vectors([x])[0]),
                                     native_counts(prob, mask, cutoff), drift.luminance_stats(x), emb))
    tmp = run / "scores.jsonl.tmp"
    with open(tmp, "w") as f:
        for row in out_rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, run / "scores.jsonl")
    clean_report(run / "scores.jsonl", run / "bundle.json", run / "reports")
    n_test = sum(1 for r in out_rows if r["split"] == "test")
    n_val = sum(1 for r in out_rows if r["split"] == "val")
    if any(not np.isfinite(r["image_score"]) for r in out_rows):
        raise ValueError("nonfinite image score")
    return {"test_rows": n_test, "val_rows": n_val, "categories": cats}


# ---------------------------------------------------------------- overlays


def overlay_image(rgb: np.ndarray, mask: np.ndarray, prob256: np.ndarray, cutoff: float) -> np.ndarray:
    """Original | copy with the predicted region filled red and the true mask outlined green (RGB)."""
    h, w = mask.shape
    pred = cv2.resize(prob256, (w, h), interpolation=cv2.INTER_LINEAR) >= cutoff
    right = rgb.copy()
    right[pred] = (255, 0, 0)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(right, contours, -1, (0, 255, 0), max(1, w // 256))
    return np.concatenate([rgb, right], axis=1)


def write_overlays(data: Path, run: Path, out: Path, device: str = "cpu") -> list[Path]:
    """Overlays for the worst real defects listed in run/reports/worst.csv (kept in work/, never committed)."""
    from .model import predict

    data, run, out = Path(data), Path(run), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    bundle = json.loads((run / "bundle.json").read_text())
    rows = {r["id"]: r for r in D.load_rows(data / "test.csv")}
    with open(run / "reports" / "worst.csv", newline="") as f:
        worst = list(csv.DictReader(f))
    nets, written = {}, []
    for k, w in enumerate(worst):
        cat = w["category"]
        if cat not in nets:
            nets[cat] = load_model(run / cat / "best.pt", device)
        rgb, mask = D.read_sample(data, rows[w["id"]])
        prob, _ = predict(nets[cat], rgb)
        img = overlay_image(rgb, mask, prob, bundle["categories"][cat]["pixel_cutoff"])
        path = out / f"{k:02d}-{cat}-{w['type']}-{Path(w['id']).stem}.png"
        cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        written.append(path)
    return written


# ---------------------------------------------------------------- reports

def load_scores(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _metrics(rows: list[dict], thr: float) -> dict:
    y = np.array([r["defect"] != "good" for r in rows])
    s = np.array([r["image_score"] for r in rows])
    b = np.array([r["baseline_score"] for r in rows])
    pred = s > thr
    dice = [dice_iou(r["tp"], r["fp"], r["fn"]) for r, yy in zip(rows, y) if yy]
    return {
        "unet_auroc": auroc(y, s), "baseline_auroc": auroc(y, b),
        "accuracy": float((pred == y).mean()),
        "good_fpr": float(pred[~y].mean()) if (~y).any() else float("nan"),
        "dice": float(np.mean([d for d, _ in dice])) if dice else float("nan"),
        "iou": float(np.mean([i for _, i in dice])) if dice else float("nan"),
    }


def _boot_indices(y: np.ndarray, seed: int, n: int = N_BOOT) -> list[np.ndarray]:
    rng = np.random.Generator(np.random.PCG64(seed))
    good, bad = np.flatnonzero(~y), np.flatnonzero(y)
    return [np.concatenate([rng.choice(good, good.size, replace=True), rng.choice(bad, bad.size, replace=True)])
            for _ in range(n)]


def _ci(values) -> tuple[float, float]:
    v = np.asarray(values, np.float64)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def _by(rows, category, condition, split="test"):
    return sorted((r for r in rows if r["category"] == category and r["condition"] == condition
                   and r["split"] == split), key=lambda r: r["id"])


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.6f}" if isinstance(x, float) else x for x in r])


def clean_report(scores_jsonl: Path, bundle_json: Path, out_dir: Path) -> None:
    rows = load_scores(scores_jsonl)
    bundle = json.loads(Path(bundle_json).read_text())
    out_dir = Path(out_dir)
    clean, types, worst = [], [], []
    for cat, b in bundle["categories"].items():
        cr = _by(rows, cat, "clean")
        thr = b["image_threshold"]
        m = _metrics(cr, thr)
        y = np.array([r["defect"] != "good" for r in cr])
        boots = [_metrics([cr[i] for i in idx], thr) for idx in _boot_indices(y, 44)]
        line = [cat, len(cr), int((~y).sum()), int(y.sum())]
        for k in ("baseline_auroc", "unet_auroc", "dice", "iou", "accuracy"):
            lo, hi = _ci([bm[k] for bm in boots])
            line += [m[k], lo, hi]
        line.append(m["good_fpr"])
        clean.append(line)
        for t in sorted({r["defect"] for r in cr if r["defect"] != "good"}):
            tr = [r for r in cr if r["defect"] == t]
            misses = sum(1 for r in tr if not r["image_score"] > thr)
            types.append([cat, t, len(tr), misses, float(np.mean([dice_iou(r["tp"], r["fp"], r["fn"])[0] for r in tr]))])
        bad = sorted((r for r in cr if r["defect"] != "good"),
                     key=lambda r: (dice_iou(r["tp"], r["fp"], r["fn"])[0], r["id"]))[:2]
        worst += [[cat, r["id"], r["defect"], dice_iou(r["tp"], r["fp"], r["fn"])[0]] for r in bad]
    header = ["category", "n", "n_good", "n_defective"]
    for k in ("baseline_auroc", "unet_auroc", "dice", "iou", "accuracy"):
        header += [k, f"{k}_lo", f"{k}_hi"]
    header.append("good_fpr")
    _write_csv(out_dir / "clean.csv", header, clean)
    _write_csv(out_dir / "defect_types.csv", ["category", "type", "n", "misses", "mean_dice"], types)
    _write_csv(out_dir / "worst.csv", ["category", "id", "type", "dice"], worst)


def draw_windows(good_ids: list[str], n_windows: int, seed: int) -> list[list[str]]:
    ids = sorted(good_ids)
    rng = np.random.Generator(np.random.PCG64(seed))
    return [[ids[i] for i in rng.choice(len(ids), size=drift.WINDOW, replace=False)] for _ in range(n_windows)]


def window_rows(rows: list[dict], window_ids: list[str]) -> dict[str, list[dict]]:
    want = set(window_ids)
    return {c: [r for r in rows if r["condition"] == c and r["id"] in want and r["split"] == "test"]
            for c in CONDITIONS}


def shift_report(scores_jsonl: Path, bundle_json: Path, out_dir: Path) -> None:
    rows = load_scores(scores_jsonl)
    bundle = json.loads(Path(bundle_json).read_text())
    out_dir = Path(out_dir)
    table = []
    for cat, b in bundle["categories"].items():
        thr, ref = b["image_threshold"], b["drift"]
        per = {c: _by(rows, cat, c) for c in CONDITIONS}
        ids = [r["id"] for r in per["clean"]]
        for c in CONDITIONS:
            if [r["id"] for r in per[c]] != ids:
                raise ValueError(f"{cat}/{c}: test ids differ from clean")
        y = np.array([r["defect"] != "good" for r in per["clean"]])
        idxs = _boot_indices(y, 44)
        point = {c: _metrics(per[c], thr) for c in CONDITIONS}
        boot = {c: [_metrics([per[c][i] for i in idx], thr) for idx in idxs] for c in CONDITIONS}
        good_ids = [r["id"] for r in per["clean"] if r["defect"] == "good"]
        windows = draw_windows(good_ids, N_WINDOWS, 45)
        cat_rows = [r for r in rows if r["category"] == cat]
        scored = {c: [] for c in CONDITIONS}
        for w in windows:
            for c, wr in window_rows(cat_rows, w).items():
                scored[c].append(drift.score_window(ref, wr))
        for c in CONDITIONS:
            line = [cat, c, len(per[c])]
            for k in ("accuracy", "unet_auroc", "dice"):
                deltas = [boot[c][j][k] - boot["clean"][j][k] for j in range(len(idxs))]
                lo, hi = _ci(deltas)
                line += [point[c][k] - point["clean"][k], lo, hi]
            alerts = sum(s["alert"] for s in scored[c])
            line += [float(np.median([s["score"] for s in scored[c]])), ref["threshold"], alerts, alerts / N_WINDOWS]
            table.append(line)
    header = ["category", "condition", "n", "accuracy_delta", "accuracy_delta_lo", "accuracy_delta_hi",
              "auc_delta", "auc_delta_lo", "auc_delta_hi", "dice_delta", "dice_delta_lo", "dice_delta_hi",
              "median_window_score", "alert_threshold", "alerts", "alert_fraction"]
    _write_csv(out_dir / "shifts.csv", header, table)
    _plot_shifts(table, out_dir / "shift.png")


def _plot_shifts(table: list[list], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cats = list(dict.fromkeys(r[0] for r in table))
    fig, axes = plt.subplots(1, len(cats), figsize=(4 * len(cats), 3.6), sharey=True, squeeze=False)
    x = np.arange(len(CONDITIONS))
    for ax, cat in zip(axes[0], cats):
        rs = [r for r in table if r[0] == cat]
        ax.bar(x - 0.2, [100 * r[3] for r in rs], 0.4, label="accuracy change (pp)", color="#4C72B0")
        ax.bar(x + 0.2, [100 * r[9] for r in rs], 0.4, label="Dice change (pp)", color="#DD8452")
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x, CONDITIONS, rotation=30)
        ax.set_title(cat)
        ax2 = ax.twinx()
        ax2.plot(x, [r[15] for r in rs], "o-", color="#C44E52", label="alert fraction")
        ax2.set_ylim(-0.02, 1.02)
        if cat == cats[-1]:
            ax2.set_ylabel("alert fraction")
        else:
            ax2.set_yticklabels([])
    axes[0][0].set_ylabel("change vs clean (pp)")
    h1, l1 = axes[0][0].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=3, frameon=False)
    fig.suptitle("Simulated shifts on MVTec AD test images: performance change and drift alerts")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)
