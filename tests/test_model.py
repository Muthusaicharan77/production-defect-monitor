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


# ---------------------------------------------------------------- Task 4

import io
import tarfile

from inspectline import kaggle


def test_timeout_checkpoints_epoch(tmp_path, monkeypatch):
    ticks = iter([0.0, 0.0, 0.0] + [1e9] * 100)  # start, category check, epoch 1 ok, then expired
    monkeypatch.setattr(model, "_now", lambda: next(ticks))
    res = model.train(tmp_path / "d", tmp_path / "r", "cpu", epochs=3, max_minutes=1, resume=False, fixture=True)
    assert res["status"] == {"carpet": "capped"}
    saved = json.loads((tmp_path / "r" / "train.json").read_text())
    assert saved["status"] == {"carpet": "capped"}
    last = model.load_checkpoint(tmp_path / "r" / "carpet" / "last.pt", "cpu")
    assert last["epoch"] == 1 and len(last["history"]) == 1
    assert not list((tmp_path / "r").rglob("*.tmp"))


def test_timing_fixture(tmp_path):
    model.train(tmp_path / "d", tmp_path / "unused", "cpu", epochs=1, max_minutes=0, resume=False, fixture=True)
    out = model.timing(tmp_path / "d", tmp_path / "timing.json", "cpu", warmup=1, steps=2, pretrained=False)
    saved = json.loads((tmp_path / "timing.json").read_text())
    assert saved == out
    assert out["measured_steps"] == 2 and out["warmup_steps"] == 1
    assert 0 < out["median_s"] <= out["p95_s"]
    assert out["category"] == "carpet" and out["device"] == "cpu"


def _notebook(tmp_path):
    p = tmp_path / "nb.ipynb"
    kaggle.build_notebook(p)
    return json.loads(p.read_text())


def _embedded_names(nb):
    import base64
    import re

    src = "".join("".join(c["source"]) for c in nb["cells"])
    b64 = re.search(r'SOURCE_TGZ = "([A-Za-z0-9+/=]+)"', src).group(1)
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(b64))) as t:
        return t.getnames()


def test_notebook_archive_allowlist(tmp_path):
    nb = _notebook(tmp_path)
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] == 5
    ids = [c["id"] for c in nb["cells"]]
    assert len(ids) == len(set(ids))
    names = _embedded_names(nb)
    assert {"pyproject.toml", "uv.lock", ".python-version", "inspectline/model.py"} <= set(names)
    for n in names:
        assert n in kaggle.ALLOW_FILES or (n.startswith("inspectline/") and n.endswith((".py", ".html")))
        assert not n.startswith(("work/", "tests/", ".git")) and "kaggle.json" not in n and ".env" not in n
    params = "".join(nb["cells"][1]["source"])
    assert 'RUN_MODE = "timing"' in params and 'RESUME_ARCHIVE = ""' in params
    assert "EPOCHS = 12" in params and "TRAIN_MINUTES = 140" in params


def test_notebook_cells_check_returncode(tmp_path):
    nb = _notebook(tmp_path)
    code = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
    helper = [c for c in code if "def run(" in c]
    assert len(helper) == 1
    for c in code:
        if c is helper[0]:
            continue
        assert "subprocess" not in c and "os.system" not in c
        assert not any(line.lstrip().startswith(("!", "%")) for line in c.splitlines())
    ns = {}
    exec(helper[0].split("# --- unpack")[0], ns)
    import subprocess

    with pytest.raises(subprocess.CalledProcessError):
        ns["run"](["false"])


def _tgz(path, members):
    with tarfile.open(path, "w:gz") as t:
        for name, kind in members:
            ti = tarfile.TarInfo(name)
            if kind == "sym":
                ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
                t.addfile(ti)
            else:
                ti.size = 3
                t.addfile(ti, io.BytesIO(b"abc"))


def test_safe_extract_rejects_traversal(tmp_path):
    for bad in ([("/etc/x", "file")], [("../x", "file")], [("ok.txt", "file"), ("link", "sym")]):
        arc, dest = tmp_path / "a.tgz", tmp_path / "dest"
        _tgz(arc, bad)
        with pytest.raises(ValueError):
            kaggle.safe_extract(arc, dest)
        assert not dest.exists() or not any(dest.iterdir())
    _tgz(arc, [("carpet/best.pt", "file")])
    kaggle.safe_extract(arc, dest)
    assert (dest / "carpet" / "best.pt").read_bytes() == b"abc"


def test_pack_run_roundtrip(tmp_path):
    run = tmp_path / "run"
    (run / "carpet").mkdir(parents=True)
    (run / "carpet" / "best.pt").write_bytes(b"b")
    (run / "carpet" / "last.pt").write_bytes(b"l")
    (run / "train.json").write_text("{}")
    kaggle.pack_run(run, tmp_path / "with.tgz", include_last=True)
    kaggle.pack_run(run, tmp_path / "without.tgz", include_last=False)
    with tarfile.open(tmp_path / "with.tgz") as t:
        assert set(t.getnames()) >= {"carpet/best.pt", "carpet/last.pt", "train.json"}
    with tarfile.open(tmp_path / "without.tgz") as t:
        assert "carpet/last.pt" not in t.getnames() and "carpet/best.pt" in t.getnames()


def test_notebook_setup_needs_no_venv():
    # Kaggle's Python 3.13 image has no ensurepip: `python3 -m venv` failed version 1 after 16 s.
    setup = kaggle.SETUP
    assert "venv" not in setup
    assert "pip install -q --target /kaggle/temp/uv-tool uv==0.13.15" in setup
    assert "/kaggle/temp/uv-tool/bin/uv sync --locked --extra cu126" in setup
