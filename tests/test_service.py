import base64
import json
import sqlite3
import uuid

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from inspectline import drift, model
from inspectline.fixture import checkerboard, service_fixture
from inspectline.service import create_app


def png(rgb):
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR) if rgb.ndim == 3 else rgb)
    return buf.tobytes()


def rid(i):
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"test/{i}"))


def rows_in(db):
    with sqlite3.connect(db) as c:
        return c.execute("select count(*) from predictions").fetchone()[0]


def post(client, body, i, cat="carpet"):
    return client.post(f"/predict/{cat}", content=body, headers={"X-Request-ID": rid(i)})


def stub_loader(model_id):
    def loader(cat):
        def predict(rgb):
            e = np.zeros(512, np.float32)
            e[0] = 1
            return np.zeros((256, 256), np.float32), e

        return predict, f"{model_id}-{cat}"

    return loader


def stub_run(tmp_path, cats=("carpet",)):
    ref, _, _ = service_fixture()
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    bundle = {"categories": {c: dict(ref["categories"]["carpet"]) for c in cats}}
    (run / "bundle.json").write_text(json.dumps(bundle))
    return run


def test_health_and_dashboard(tmp_path):
    c = TestClient(create_app(tmp_path, tmp_path / "db.sqlite", fixture=True))
    h = c.get("/health").json()
    assert h == {"status": "ok", "fixture": True, "categories": ["carpet"]}
    page = c.get("/")
    assert page.status_code == 200 and "FIXTURE" in page.text and "/drift/" in page.text


def test_prediction_retry_and_restart(tmp_path):
    db = tmp_path / "db.sqlite"
    _, clean, _ = service_fixture()
    c = TestClient(create_app(tmp_path, db, fixture=True))
    r1 = post(c, clean[0], 1)
    assert r1.status_code == 200
    body = r1.json()
    assert set(body) >= {"request_id", "category", "score", "defect", "mask_png", "timestamp", "model_id"}
    mask = cv2.imdecode(np.frombuffer(base64.b64decode(body["mask_png"]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (256, 256)
    r2 = post(c, clean[0], 1)
    assert r2.status_code == 200 and r2.json() == body and rows_in(db) == 1
    c2 = TestClient(create_app(tmp_path, db, fixture=True))  # restart on the same database
    assert post(c2, clean[0], 1).json() == body and rows_in(db) == 1
    assert c2.get("/drift/carpet").json()["count"] == 1
    assert post(c2, png(checkerboard(10, 20)), 1).status_code == 409  # same id, other image
    assert rows_in(db) == 1


def test_warmup_and_alert(tmp_path):
    _, clean, bright = service_fixture()
    c = TestClient(create_app(tmp_path, tmp_path / "db.sqlite", fixture=True))
    for i in range(19):
        assert post(c, clean[i], i).status_code == 200
    d = c.get("/drift/carpet").json()
    assert d["count"] == 19 and d["score"] is None and d["alert"] is False
    post(c, clean[19], 19)
    d = c.get("/drift/carpet").json()
    assert d["count"] == 20 and d["score"] == 0 and d["alert"] is False
    for i in range(20):
        post(c, bright[i], 100 + i)
    d = c.get("/drift/carpet").json()
    assert d["count"] == 20 and d["alert"] is True and d["stats_distance"] > 0


def test_mixed_category_or_version_window(tmp_path):
    db = tmp_path / "db.sqlite"
    run = stub_run(tmp_path, ("carpet", "tile"))
    _, clean, _ = service_fixture()
    a = TestClient(create_app(run, db, loader=stub_loader("v1")))
    for i in range(15):
        post(a, clean[i], i, "carpet")
        post(a, clean[i], 50 + i, "tile")
    assert a.get("/drift/carpet").json()["count"] == 15
    b = TestClient(create_app(run, db, loader=stub_loader("v2")))  # new model version
    for i in range(5):
        post(b, clean[i], 200 + i, "carpet")
    assert b.get("/drift/carpet").json()["count"] == 5
    assert b.get("/drift/tile").json()["count"] == 0
    assert b.get("/drift/bottle").status_code == 404


def test_bad_input_leaves_no_rows(tmp_path):
    db = tmp_path / "db.sqlite"
    c = TestClient(create_app(tmp_path, db, fixture=True))
    _, clean, _ = service_fixture()
    good_png = clean[0]
    assert post(c, b"not an image", 1).status_code == 422
    assert post(c, b"", 2).status_code == 422
    assert post(c, good_png[: len(good_png) // 3], 3).status_code == 422
    assert post(c, b"\x00" * (10 * 2**20 + 1), 4).status_code == 413
    assert c.post("/predict/carpet", content=good_png).status_code == 422
    assert c.post("/predict/carpet", content=good_png, headers={"X-Request-ID": "abc"}).status_code == 422
    assert post(c, good_png, 5, "bottle").status_code == 404
    assert rows_in(db) == 0


def test_predict_gray_png(tmp_path):
    c = TestClient(create_app(tmp_path, tmp_path / "db.sqlite", fixture=True))
    gray = png(np.full((300, 200), 90, np.uint8))
    rgba = cv2.imencode(".png", np.full((64, 64, 4), 200, np.uint8))[1].tobytes()
    assert post(c, gray, 1).status_code == 200
    assert post(c, rgba, 2).status_code == 200


def test_real_checkpoint_load(tmp_path):
    from inspectline.evaluate import _sha256

    run = stub_run(tmp_path)
    (run / "carpet").mkdir()
    torch.manual_seed(0)
    torch.save(model.build_model(pretrained=False).state_dict(), run / "carpet" / "best.pt")
    bundle = json.loads((run / "bundle.json").read_text())
    bundle["categories"]["carpet"].update(checkpoint="carpet/best.pt", sha256=_sha256(run / "carpet" / "best.pt"))
    (run / "bundle.json").write_text(json.dumps(bundle))
    c = TestClient(create_app(run, tmp_path / "db.sqlite"))
    assert c.get("/health").json()["fixture"] is False
    r = post(c, png(checkerboard(90, 140, size=320)), 1)
    assert r.status_code == 200 and r.json()["model_id"] == bundle["categories"]["carpet"]["sha256"]
    bundle["categories"]["carpet"]["sha256"] = "0" * 64
    (run / "bundle.json").write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="sha256"):
        create_app(run, tmp_path / "db2.sqlite")


def test_replay_pauses_once_after_the_clean_block(tmp_path, monkeypatch):
    import time

    import httpx

    from inspectline import service

    app = create_app(tmp_path / "run", tmp_path / "db.sqlite", fixture=True)
    monkeypatch.setattr(httpx, "Client", lambda base_url, timeout: TestClient(app))
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    out = service.replay("http://test", interval=1, expect_fixture=True, pause_after_clean=10)
    assert sleeps == [1] * 20 + [10] + [1] * 20
    assert out["clean_final_score"] == 0.0 and out["bright_final_score"] > out["threshold"]
