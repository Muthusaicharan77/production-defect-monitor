"""U-Net, synthetic defects, resumable training and prediction (spec T3)."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import data as D

SIZE = 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
BASE_CONFIG = {
    "arch": "Unet", "encoder": "resnet34", "size": SIZE, "batch": 8, "lr": 3e-4,
    "weight_decay": 0.01, "seed": 42, "patch_mix": [0.3, 0.7], "patch_offset": 35,
}
# keys that may differ between a capped run and its continuation
RESUMABLE_KEYS = {"epochs", "max_minutes"}


# ---------------------------------------------------------------- model

def build_model(pretrained: bool) -> torch.nn.Module:
    import segmentation_models_pytorch as smp

    return smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet" if pretrained else None,
        classes=1,
        activation=None,
    )


def resize256(rgb: np.ndarray) -> np.ndarray:
    if rgb.shape[:2] == (SIZE, SIZE):
        return rgb
    return cv2.resize(rgb, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def to_tensor(rgb256: np.ndarray) -> torch.Tensor:
    x = (rgb256.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


def preprocess(rgb: np.ndarray) -> torch.Tensor:
    return to_tensor(resize256(rgb))[None]


@torch.no_grad()
def predict(model: torch.nn.Module, rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (256x256 float32 probability map, 512-D L2-normalized embedding)."""
    model.eval()
    dev = next(model.parameters()).device
    x = preprocess(rgb).to(dev)
    feats = model.encoder(x)
    logits = model.segmentation_head(model.decoder(feats))
    prob = torch.sigmoid(logits)[0, 0].float().cpu().numpy()
    emb = feats[-1].float().mean(dim=(2, 3))[0].cpu().numpy()
    n = float(np.linalg.norm(emb))
    if n > 0:
        emb = emb / n
    return prob.astype(np.float32), emb.astype(np.float32)


# ---------------------------------------------------------------- synthesis

def seed_from(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


def synthesize(rgb256: np.ndarray, donor256: np.ndarray, epoch: int, image_id: str):
    """Paste a blended donor rectangle; returns (uint8 image, bool mask)."""
    rng = np.random.Generator(np.random.PCG64(seed_from(f"42:{epoch}:{image_id}")))
    H, W = rgb256.shape[:2]
    w = int(rng.integers(12, 49))
    h = int(rng.integers(4, 25))
    x = int(rng.integers(0, W - w + 1))
    y = int(rng.integers(0, H - h + 1))
    dx = int(rng.integers(0, W - w + 1))
    dy = int(rng.integers(0, H - h + 1))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    dst = rgb256[y:y + h, x:x + w].astype(np.float64)
    don = donor256[dy:dy + h, dx:dx + w].astype(np.float64)
    patch = np.clip(np.round(0.3 * dst + 0.7 * don + sign * 35), 0, 255).astype(np.uint8)
    out = rgb256.copy()
    out[y:y + h, x:x + w] = patch
    mask = np.zeros((H, W), bool)
    mask[y:y + h, x:x + w] = True
    return out, mask


def epoch_order(ids: list[str], epoch: int, category: str) -> list[int]:
    """Deterministic permutation of the 2N (clean, altered) items for one epoch."""
    rng = np.random.Generator(np.random.PCG64(seed_from(f"42:{epoch}:{category}:order")))
    return rng.permutation(2 * len(ids)).tolist()


class SynthSet(Dataset):
    """Item 2k = clean image k, item 2k+1 = synthetic defect on image k."""

    def __init__(self, images: list[np.ndarray], ids: list[str], epoch: int):
        self.images, self.ids, self.epoch = images, ids, epoch

    def __len__(self):
        return 2 * len(self.ids)

    def __getitem__(self, i):
        k, altered = divmod(i, 2)
        rgb = self.images[k]
        if altered:
            donor = self.images[(k + 1) % len(self.images)]
            rgb, m = synthesize(rgb, donor, self.epoch, self.ids[k])
        else:
            m = np.zeros(rgb.shape[:2], bool)
        return to_tensor(rgb), torch.from_numpy(m[None].astype(np.float32))


# ---------------------------------------------------------------- checkpoints

def atomic_save(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_checkpoint(path: Path, device: str) -> dict:
    return torch.load(path, map_location=device, weights_only=True)


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


def _write_history(out: Path, histories: dict[str, list[dict]]) -> None:
    tmp = out / "history.csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["category", "epoch", "train_loss", "val_dice", "seconds"])
        for cat in sorted(histories):
            for r in histories[cat]:
                w.writerow([cat, r["epoch"], f"{r['train_loss']:.6f}", f"{r['val_dice']:.6f}",
                            f"{r['seconds']:.2f}"])
    os.replace(tmp, out / "history.csv")


# ---------------------------------------------------------------- training

def _now() -> float:
    """Clock for the training deadline (patched in tests)."""
    return time.time()


def _dice_positive(logits: torch.Tensor, target: torch.Tensor) -> list[float]:
    pred = torch.sigmoid(logits) >= 0.5
    t = target > 0.5
    out = []
    for p, g in zip(pred, t):
        if g.any():
            tp = (p & g).sum().item()
            out.append(2 * tp / (p.sum().item() + g.sum().item()))
    return out


def _load_images(root: Path, rows: list[dict]) -> list[np.ndarray]:
    return [resize256(D.read_sample(root, r)[0]) for r in rows]


def _set_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train(data: Path, out: Path, device: str, epochs: int, max_minutes: float, resume: bool,
          fixture: bool = False) -> dict:
    data, out = Path(data), Path(out)
    t_start = time.time()
    start = _now()
    deadline = start + max_minutes * 60
    if fixture and not (data / "train.csv").exists():
        from .fixture import write_train_fixture

        write_train_fixture(data)
    manifest = data / "train.csv"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    rows = D.load_rows(manifest)
    categories = [c for c in D.CATEGORIES if any(r["category"] == c for r in rows)]
    use_amp = device == "cuda"
    config = dict(BASE_CONFIG, epochs=epochs, max_minutes=max_minutes, amp=use_amp,
                  fixture=fixture, pretrained=not fixture, workers=0 if fixture else 2,
                  categories=categories)

    # refuse every unsafe resume before any optimizer update
    for cat in categories:
        last = out / cat / "last.pt"
        if last.exists() and not resume:
            raise FileExistsError(f"{last} exists; pass --resume or use a fresh output directory")
        if resume and last.exists():
            ck = load_checkpoint(last, "cpu")
            if ck["manifest_sha256"] != digest:
                raise ValueError(f"manifest digest differs from {last}; refusing to resume")
            old = {k: v for k, v in ck["config"].items() if k not in RESUMABLE_KEYS}
            new = {k: v for k, v in config.items() if k not in RESUMABLE_KEYS}
            if old != new:
                raise ValueError(f"config differs from {last}: {old} vs {new}")

    out.mkdir(parents=True, exist_ok=True)
    status = {c: "pending" for c in categories}
    histories: dict[str, list[dict]] = {}
    timing = {}
    for cat in categories:
        if _now() >= deadline:
            status[cat] = "capped"
            continue
        status[cat], histories[cat], timing[cat] = _train_category(
            data, out / cat, rows, cat, device, config, digest, resume, deadline)
        _write_history(out, histories)
    for cat in categories:  # include histories of categories finished in earlier sessions
        if cat not in histories and (out / cat / "last.pt").exists():
            histories[cat] = load_checkpoint(out / cat / "last.pt", "cpu")["history"]
    _write_history(out, histories)
    result = {"manifest_sha256": digest, "config": config, "status": status,
              "seconds": round(time.time() - t_start, 1)}
    _write_json(out / "timing.json", timing)
    _write_json(out / "train.json", result)
    return result


def _train_step(model, opt, scaler, loss_fn, x, y, dev, amp) -> float:
    x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
        logits = model(x)
    loss = loss_fn(logits.float(), y)
    if not torch.isfinite(loss):
        return float("nan")
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    return loss.item()


def _train_category(data, cdir: Path, rows, cat, device, config, digest, resume, deadline):
    t_cat = time.time()
    tr = sorted((r for r in rows if r["category"] == cat and r["split"] == "train"), key=lambda r: r["id"])
    va = sorted((r for r in rows if r["category"] == cat and r["split"] == "val"), key=lambda r: r["id"])
    tr_imgs, va_imgs = _load_images(data, tr), _load_images(data, va)
    tr_ids, va_ids = [r["id"] for r in tr], [r["id"] for r in va]

    _set_seeds(config["seed"])
    dev = torch.device("cuda:0" if device == "cuda" else "cpu")
    model = build_model(config["pretrained"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    loss_fn = torch.nn.BCEWithLogitsLoss()
    start_epoch, best_score, best_epoch, best_state, history = 0, -1.0, -1, None, []

    last_path = cdir / "last.pt"
    if resume and last_path.exists():
        ck = load_checkpoint(last_path, str(dev))
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, best_score, best_epoch = ck["epoch"], ck["best_score"], ck["best_epoch"]
        best_state, history = ck["best_state"], ck["history"]

    val_set = SynthSet(va_imgs, va_ids, epoch=0)
    val_loader = DataLoader(val_set, batch_size=config["batch"], shuffle=False, num_workers=config["workers"])

    status = "complete"
    for epoch in range(start_epoch, config["epochs"]):
        if _now() >= deadline:
            status = "capped"
            break
        t0 = time.time()
        model.train()
        ds = SynthSet(tr_imgs, tr_ids, epoch=epoch)
        order = epoch_order(tr_ids, epoch, cat)
        loader = DataLoader(torch.utils.data.Subset(ds, order), batch_size=config["batch"],
                            shuffle=False, num_workers=config["workers"], drop_last=False)
        losses = []
        for x, y in loader:
            loss = _train_step(model, opt, scaler, loss_fn, x, y, dev, config["amp"])
            if not np.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss in {cat} epoch {epoch + 1}; last.pt kept")
            losses.append(loss)

        model.eval()
        dices = []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(dev), y.to(dev)
                with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=config["amp"]):
                    logits = model(x)
                dices += _dice_positive(logits.float(), y)
        val_dice = float(np.mean(dices)) if dices else 0.0
        if val_dice > best_score:  # strict: earliest epoch wins ties
            best_score, best_epoch = val_dice, epoch + 1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            atomic_save(best_state, cdir / "best.pt")
        history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)),
                        "val_dice": val_dice, "seconds": time.time() - t0})
        atomic_save({
            "epoch": epoch + 1, "model": model.state_dict(), "optimizer": opt.state_dict(),
            "scaler": scaler.state_dict(), "best_score": best_score, "best_epoch": best_epoch,
            "best_state": best_state, "config": config, "manifest_sha256": digest, "history": history,
        }, last_path)
    if start_epoch >= config["epochs"]:
        status = "complete"
    return status, history, round(time.time() - t_cat, 1)


# ---------------------------------------------------------------- timing

def _driver() -> str:
    import subprocess

    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def timing(data: Path, out: Path, device: str, warmup: int = 10, steps: int = 50,
           category: str = "carpet", pretrained: bool = True) -> dict:
    """Time full optimizer steps (data wait included) on one category; weights are discarded."""
    data, out = Path(data), Path(out)
    rows = D.load_rows(data / "train.csv")
    tr = sorted((r for r in rows if r["category"] == category and r["split"] == "train"), key=lambda r: r["id"])
    imgs, ids = _load_images(data, tr), [r["id"] for r in tr]
    cuda = device == "cuda"
    dev = torch.device("cuda:0" if cuda else "cpu")
    _set_seeds(BASE_CONFIG["seed"])
    net = build_model(pretrained).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=BASE_CONFIG["lr"], weight_decay=BASE_CONFIG["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    net.train()
    if cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    def batches():
        epoch = 0
        while True:
            ds = SynthSet(imgs, ids, epoch=epoch)
            yield from DataLoader(torch.utils.data.Subset(ds, epoch_order(ids, epoch, category)),
                                  batch_size=BASE_CONFIG["batch"], num_workers=0 if not cuda else 2)
            epoch += 1

    it = batches()
    times = []
    for i in range(warmup + steps):
        if cuda:
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        x, y = next(it)
        loss = _train_step(net, opt, scaler, loss_fn, x, y, dev, cuda)
        if cuda:
            torch.cuda.synchronize(dev)
        if not np.isfinite(loss):
            raise FloatingPointError("nonfinite loss during timing")
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    prep = {}
    if (data / "prepare.json").exists():
        prep = json.loads((data / "prepare.json").read_text())
    res = {
        "category": category, "device": device, "warmup_steps": warmup, "measured_steps": steps,
        "batch": BASE_CONFIG["batch"], "median_s": float(np.median(times)),
        "p95_s": float(np.percentile(times, 95, method="higher")),
        "peak_allocated_mib": float(torch.cuda.max_memory_allocated(dev) / 2**20) if cuda else None,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "driver": _driver() if cuda else None, "torch": torch.__version__,
        "prepare_seconds": prep.get("seconds"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    _write_json(out, res)
    return res
