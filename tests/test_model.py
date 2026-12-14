import json
from pathlib import Path

import numpy as np
import pytest
import torch

from inspectline import model
from inspectline.fixture import write_train_fixture


def rng_img(seed):
    return np.random.default_rng(seed).integers(0, 256, (256, 256, 3), dtype=np.uint8)


def test_synthesis_is_reproducible():
    dst, donor = rng_img(1), rng_img(2)
    a, ma = model.synthesize(dst, donor, 3, "data/x.png")
    b, mb = model.synthesize(dst, donor, 3, "data/x.png")
    assert a.tobytes() == b.tobytes() and (ma == mb).all()
    assert a.dtype == np.uint8 and ma.dtype == bool and ma.shape == (256, 256)
    ys, xs = np.nonzero(ma)
    h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
    assert ma.sum() == h * w and 12 <= w <= 48 and 4 <= h <= 24
    assert (a[~ma] == dst[~ma]).all()
    c, mc = model.synthesize(dst, donor, 4, "data/x.png")
    assert not (mc == ma).all() or c.tobytes() != a.tobytes()


def test_synthesis_patch_formula():
    dst = np.full((256, 256, 3), 100, np.uint8)
    donor = np.full((256, 256, 3), 200, np.uint8)
    a, m = model.synthesize(dst, donor, 0, "id")
    vals = set(np.unique(a[m]).tolist())
    assert vals <= {round(0.3 * 100 + 0.7 * 200 + 35), round(0.3 * 100 + 0.7 * 200 - 35)}


@pytest.fixture(scope="module")
def fixture_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("fx")
    data, out = root / "data", root / "run"
    res = model.train(data, out, "cpu", epochs=1, max_minutes=15, resume=False, fixture=True)
    return data, out, res


def test_fixture_train_outputs(fixture_run):
    data, out, res = fixture_run
    assert res["status"]["carpet"] == "complete"
    assert (out / "carpet" / "best.pt").exists() and (out / "carpet" / "last.pt").exists()
    for name in ("timing.json", "history.csv", "train.json"):
        assert (out / name).exists()
    hist = (out / "history.csv").read_text().splitlines()
    assert hist[0] == "category,epoch,train_loss,val_dice,seconds"
    assert np.isfinite(float(hist[1].split(",")[2]))
    last = model.load_checkpoint(out / "carpet" / "last.pt", "cpu")
    assert last["optimizer"]["state"][0]["step"].item() == 2


def test_predict_from_best(fixture_run):
    data, out, _ = fixture_run
    m = model.build_model(pretrained=False)
    m.load_state_dict(model.load_checkpoint(out / "carpet" / "best.pt", "cpu"))
    prob, emb = model.predict(m, rng_img(5)[:300, :200])
    assert prob.shape == (256, 256) and prob.dtype == np.float32
    assert 0 <= prob.min() and prob.max() <= 1
    assert emb.shape == (512,) and abs(np.linalg.norm(emb) - 1) < 1e-5


def test_resume_manifest_mismatch(fixture_run, tmp_path):
    data, out, _ = fixture_run
    import shutil

    d2, o2 = tmp_path / "data", tmp_path / "run"
    shutil.copytree(data, d2)
    shutil.copytree(out, o2)
    before = (o2 / "carpet" / "last.pt").read_bytes()
    csv = d2 / "train.csv"
    rows = csv.read_text().splitlines()
    csv.write_text("\n".join(rows[:-1]) + "\n")  # drop one row -> different digest
    with pytest.raises(ValueError, match="manifest"):
        model.train(d2, o2, "cpu", epochs=2, max_minutes=15, resume=True, fixture=True)
    assert (o2 / "carpet" / "last.pt").read_bytes() == before


def test_refuses_overwrite_without_resume(fixture_run):
    data, out, _ = fixture_run
    with pytest.raises(FileExistsError):
        model.train(data, out, "cpu", epochs=1, max_minutes=15, resume=False, fixture=True)


def test_resume_state(tmp_path):
    a_data, a_out = tmp_path / "a" / "data", tmp_path / "a" / "run"
    model.train(a_data, a_out, "cpu", epochs=1, max_minutes=15, resume=False, fixture=True)
    model.train(a_data, a_out, "cpu", epochs=2, max_minutes=15, resume=True, fixture=True)
    b_data, b_out = tmp_path / "b" / "data", tmp_path / "b" / "run"
    model.train(b_data, b_out, "cpu", epochs=2, max_minutes=15, resume=False, fixture=True)
    la = model.load_checkpoint(a_out / "carpet" / "last.pt", "cpu")
    lb = model.load_checkpoint(b_out / "carpet" / "last.pt", "cpu")
    assert la["epoch"] == lb["epoch"] == 2
    assert la["optimizer"]["state"][0]["step"].item() == 4
    assert la["best_score"] == lb["best_score"] and la["best_epoch"] == lb["best_epoch"]
    for k in lb["model"]:
        assert torch.equal(la["model"][k], lb["model"][k]), k
    ids = [f"i{i}" for i in range(8)]
    assert model.epoch_order(ids, 1, "carpet") == model.epoch_order(ids, 1, "carpet")
    assert model.epoch_order(ids, 1, "carpet") != model.epoch_order(ids, 2, "carpet")
