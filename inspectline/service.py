"""Local inference service with SQLite prediction log and drift endpoint (spec T8)."""

from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import data as D
from . import drift

MAX_BODY = 10 * 2**20
WINDOW = drift.WINDOW
SCHEMA = """
create table if not exists predictions (
    seq integer primary key autoincrement,
    request_id text unique not null,
    category text not null,
    model_id text not null,
    image_sha256 text not null,
    response_json text not null,
    stats_json text not null,
    embedding_json text not null,
    created_utc text not null
);
create index if not exists predictions_window on predictions (category, model_id, seq);
"""

Predict = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def checkpoint_loader(run_dir: Path, bundle: dict) -> Callable[[str], tuple[Predict, str]]:
    """Default loader: verify the checkpoint hash in the bundle, then load the U-Net on CPU."""

    def load(cat: str):
        from .evaluate import load_model
        from .model import predict

        entry = bundle["categories"][cat]
        path = Path(run_dir) / entry["checkpoint"]
        actual = _sha256_file(path)
        if actual != entry["sha256"]:
            raise ValueError(f"{cat}: checkpoint sha256 {actual} does not match bundle {entry['sha256']}")
        net = load_model(path, "cpu")
        return (lambda rgb: predict(net, rgb)), actual

    return load


def _fixture_loader(cat: str):
    def predict(rgb):
        e = np.zeros(512, np.float32)
        e[0] = 1.0
        return np.zeros((256, 256), np.float32), e

    return predict, "fixture"


def _err(status: int, detail: str) -> JSONResponse:
    return JSONResponse({"detail": detail}, status_code=status)


def create_app(run_dir: Path, db_path: Path, fixture: bool = False, loader=None) -> FastAPI:
    run_dir, db_path = Path(run_dir), Path(db_path)
    if fixture:
        from .fixture import service_fixture

        bundle = service_fixture()[0]
        loader = loader or _fixture_loader
    else:
        bundle = json.loads((run_dir / "bundle.json").read_text())
        loader = loader or checkpoint_loader(run_dir, bundle)
    cats = sorted(bundle["categories"])
    models = {c: loader(c) for c in cats}  # fails before readiness on any hash mismatch

    db_path.parent.mkdir(parents=True, exist_ok=True)

    def connect() -> sqlite3.Connection:
        con = sqlite3.connect(db_path, timeout=5.0, isolation_level=None)
        con.execute("pragma journal_mode=wal")
        con.execute("pragma busy_timeout=5000")
        return con

    con = connect()
    con.executescript(SCHEMA)
    con.close()

    app = FastAPI(title="production-defect-monitor", version="0.1.0")
    dashboard = (Path(__file__).parent / "dashboard.html").read_text()

    @app.get("/health")
    def health():
        return {"status": "ok", "fixture": fixture, "categories": cats}

    @app.get("/", response_class=HTMLResponse)
    def index():
        return dashboard

    def lookup(request_id: str):
        con = connect()
        try:
            return con.execute(
                "select category, model_id, image_sha256, response_json from predictions where request_id = ?",
                (request_id,)).fetchone()
        finally:
            con.close()

    def replay_or_conflict(row, cat, model_id, digest):
        if row[0] == cat and row[1] == model_id and row[2] == digest:
            return JSONResponse(json.loads(row[3]))
        return _err(409, "request id already used for a different category, model or image")

    @app.post("/predict/{category}")
    async def predict(category: str, request: Request):
        if category not in models:
            return _err(404, f"unknown category {category!r}")
        try:
            request_id = str(uuid.UUID(request.headers.get("x-request-id", "")))
        except ValueError:
            return _err(422, "X-Request-ID must be a UUID")
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_BODY:
            return _err(413, "body larger than 10 MiB")
        chunks, size = [], 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_BODY:
                return _err(413, "body larger than 10 MiB")
            chunks.append(chunk)
        body = b"".join(chunks)
        if not body:
            return _err(422, "empty body")
        try:
            rgb = D.read_rgb(body)
        except ValueError:
            return _err(422, "body is not a decodable PNG or JPEG image")
        digest = hashlib.sha256(body).hexdigest()
        predict_fn, model_id = models[category]
        row = lookup(request_id)
        if row is not None:
            return replay_or_conflict(row, category, model_id, digest)

        entry = bundle["categories"][category]
        prob, emb = predict_fn(rgb)
        from .evaluate import image_score

        score = image_score(prob)
        mask = ((prob >= entry["pixel_cutoff"]) * 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", mask)
        response = {
            "request_id": request_id, "category": category, "score": score,
            "defect": bool(score > entry["image_threshold"]),
            "mask_png": base64.b64encode(buf.tobytes()).decode(),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model_id": model_id,
        }
        stats = drift.luminance_stats(rgb)
        con = connect()
        try:
            con.execute("begin immediate")
            row = con.execute(
                "select category, model_id, image_sha256, response_json from predictions where request_id = ?",
                (request_id,)).fetchone()
            if row is not None:
                con.execute("rollback")
                return replay_or_conflict(row, category, model_id, digest)
            con.execute(
                "insert into predictions (request_id, category, model_id, image_sha256, response_json, "
                "stats_json, embedding_json, created_utc) values (?, ?, ?, ?, ?, ?, ?, ?)",
                (request_id, category, model_id, digest, json.dumps(response),
                 json.dumps([float(x) for x in stats]), json.dumps([round(float(x), 6) for x in emb]),
                 response["timestamp"]))
            con.execute("commit")
        except BaseException:
            if con.in_transaction:
                con.execute("rollback")
            raise
        finally:
            con.close()
        return JSONResponse(response)

    @app.get("/drift/{category}")
    def drift_status(category: str):
        if category not in models:
            return _err(404, f"unknown category {category!r}")
        model_id = models[category][1]
        con = connect()
        try:
            rows = con.execute(
                "select request_id, stats_json, embedding_json from predictions "
                "where category = ? and model_id = ? order by seq desc limit ?",
                (category, model_id, WINDOW)).fetchall()
        finally:
            con.close()
        window = [{"id": r[0], "stats": json.loads(r[1]), "embedding": json.loads(r[2])} for r in rows]
        out = drift.score_window(bundle["categories"][category]["drift"], window)
        out.update(category=category, model_id=model_id, fixture=fixture)
        return out

    return app


# ---------------------------------------------------------------- replay client

def replay(base_url: str, interval: float, expect_fixture: bool, pause_after_clean: float = 0.0) -> dict:
    import time

    import httpx

    from .fixture import service_fixture

    _, clean, bright = service_fixture()
    deadline = time.time() + 30
    with httpx.Client(base_url=base_url, timeout=30) as c:
        while True:
            try:
                h = c.get("/health").json()
                break
            except (httpx.HTTPError, ValueError):
                if time.time() > deadline:
                    raise RuntimeError(f"service at {base_url} not healthy after 30 s")
                time.sleep(1)
        if expect_fixture and not h.get("fixture"):
            raise RuntimeError("service is not in fixture mode")
        states = []
        for i, img in enumerate(clean + bright):
            rid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"defect-monitor-replay/{i}"))
            r = c.post("/predict/carpet", content=img, headers={"X-Request-ID": rid})
            r.raise_for_status()
            d = c.get("/drift/carpet").json()
            states.append(d)
            phase = "clean" if i < 20 else "bright"
            score = "warm-up" if d["score"] is None else f"{d['score']:.3g}"
            print(f"{i + 1:2d} {phase:6s} count={d['count']:2d} score={score} "
                  f"threshold={d['threshold']:.3g} alert={d['alert']}", flush=True)
            if interval:
                time.sleep(interval)
            if i == 19 and pause_after_clean:  # demo pacing: hold the full clean window on screen
                time.sleep(pause_after_clean)
    clean_final, bright_final = states[19], states[39]
    if expect_fixture:
        if any(s["alert"] for s in states[:20]):
            raise AssertionError("a clean fixture window raised an alert")
        if not all(s["alert"] for s in states[20:]):
            raise AssertionError("a shifted fixture window did not raise an alert")
    result = {"clean_final_score": clean_final["score"], "bright_final_score": bright_final["score"],
              "threshold": bright_final["threshold"]}
    print(json.dumps(result))
    return result
