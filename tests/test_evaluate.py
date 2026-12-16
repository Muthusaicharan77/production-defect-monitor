import json

import numpy as np
import pytest
import torch

from inspectline import evaluate as E
from inspectline import model
from inspectline.fixture import write_eval_fixture


def test_perfect_and_missed():
    m = np.zeros((10, 10), bool)
    m[2:5, 2:5] = True
    tp, fp, fn = E.native_counts(m.astype(np.float32), m, 0.5)
    assert (tp, fp, fn) == (9, 0, 0) and E.dice_iou(tp, fp, fn) == (1.0, 1.0)
    tp, fp, fn = E.native_counts(np.zeros((10, 10), np.float32), m, 0.5)
    assert (tp, fp, fn) == (0, 0, 9) and E.dice_iou(tp, fp, fn) == (0.0, 0.0)


def test_single_native_positive():
    m = np.zeros((1024, 1024), bool)
    m[500, 700] = True
    tp, fp, fn = E.native_counts(np.zeros((256, 256), np.float32), m, 0.5)
    assert (tp, fp, fn) == (0, 0, 1)
    prob = np.zeros((256, 256), np.float32)
    prob[120:130, 170:180] = 1.0
    tp, fp, fn = E.native_counts(prob, m, 0.5)
    assert tp == 1 and fn == 0


def test_tied_auc():
    assert E.auroc([0, 1, 0, 1], [0.3, 0.3, 0.3, 0.3]) == 0.5


def test_nearest_normal():
    train = np.stack([np.zeros(768), np.ones(768)])
    assert E.nearest_normal(train, np.full(768, 0.25)) == pytest.approx(0.25)
    v = E.baseline_vectors([np.full((40, 30, 3), 255, np.uint8)])
    assert v.shape == (1, 768) and np.allclose(v, 1.0)


def test_image_score_and_thresholds():
    p = np.zeros((256, 256), np.float32)
    p.flat[:656] = 1.0
    assert E.image_score(p) == pytest.approx(1.0)
    p.flat[:656] = 0.5
    p.flat[656:1312] = 1.0
    assert E.image_score(p) == pytest.approx(1.0)
    assert E.fit_image_threshold([0.1, 0.2, 0.3, 0.9]) == 0.9  # method="higher"
    masks = [np.zeros((256, 256), bool)]
    masks[0][:10, :10] = True
    probs = [np.where(masks[0], 0.95, 0.0).astype(np.float32)]
    assert E.tune_pixel_cutoff(probs, masks) == pytest.approx(0.9)  # all cutoffs tie -> highest


def make_fixture(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    write_eval_fixture(data)
    torch.manual_seed(0)
    net = model.build_model(pretrained=False)
    (run / "carpet").mkdir(parents=True)
    torch.save(net.state_dict(), run / "carpet" / "best.pt")
    return data, run


@pytest.fixture(scope="module")
def assessed(tmp_path_factory):
    data, run = make_fixture(tmp_path_factory.mktemp("ev"))
    res = E.assess(data, run, "cpu")
    return data, run, res


def test_assess_fixture_rows(assessed):
    data, run, res = assessed
    rows = [json.loads(l) for l in (run / "scores.jsonl").read_text().splitlines()]
    test_rows = [r for r in rows if r["split"] == "test"]
    val_rows = [r for r in rows if r["split"] == "val"]
    n_test = sum(1 for _ in open(data / "test.csv")) - 1
    assert len(test_rows) == 5 * n_test and len(val_rows) == 20
    assert {r["condition"] for r in test_rows} == set(E.CONDITIONS)
    keys = {"id", "category", "split", "condition", "defect", "image_score", "baseline_score",
            "tp", "fp", "fn", "stats", "embedding"}
    for r in rows:
        assert set(r) == keys
        assert np.isfinite(r["image_score"]) and np.isfinite(r["baseline_score"])
        assert len(r["stats"]) == 3 and len(r["embedding"]) == 512
    bundle = json.loads((run / "bundle.json").read_text())
    c = bundle["categories"]["carpet"]
    assert set(c) >= {"checkpoint", "sha256", "image_threshold", "pixel_cutoff", "drift"}
    assert (run / "reports" / "clean.csv").exists() and (run / "reports" / "defect_types.csv").exists()


def test_thresholds_val_only(assessed, tmp_path):
    data, run, _ = assessed
    import shutil

    d2, r2 = tmp_path / "data", tmp_path / "run"
    shutil.copytree(data, d2)
    (r2 / "carpet").mkdir(parents=True)
    shutil.copy(run / "carpet" / "best.pt", r2 / "carpet" / "best.pt")
    lines = (d2 / "test.csv").read_text().splitlines()
    flipped = [lines[0]] + [l.replace(",good,", ",cut,") if ",good," in l else l.replace(",cut,", ",good,")
                            for l in lines[1:]]
    (d2 / "test.csv").write_text("\n".join(flipped) + "\n")
    E.assess(d2, r2, "cpu")
    a = json.loads((run / "bundle.json").read_text())
    b = json.loads((r2 / "bundle.json").read_text())
    assert a == b


def test_clean_report_columns(assessed):
    _, run, _ = assessed
    import csv

    clean = list(csv.DictReader(open(run / "reports" / "clean.csv")))
    assert len(clean) == 1 and clean[0]["category"] == "carpet"
    for k in ("baseline_auroc", "unet_auroc", "unet_auroc_lo", "unet_auroc_hi", "dice", "iou",
              "accuracy", "good_fpr"):
        assert np.isfinite(float(clean[0][k]))
    types = list(csv.DictReader(open(run / "reports" / "defect_types.csv")))
    assert list(types[0]) == ["category", "type", "n", "misses", "mean_dice"]


def test_shift_report_synthetic(tmp_path):
    import csv

    from inspectline import drift

    rng = np.random.default_rng(0)
    rows, ref_rows = [], []
    for i in range(30):
        bad = i >= 24
        for c in E.CONDITIONS:
            lum = 0.5 + (0.15 if c == "bright" else 0.0) + rng.normal(0, 0.01)
            emb = np.zeros(512)
            emb[0] = 1
            rows.append({"id": f"t{i:02d}", "category": "carpet", "split": "test", "condition": c,
                         "defect": "cut" if bad else "good", "image_score": float(bad) * 0.8 + rng.random() * 0.3,
                         "baseline_score": rng.random(), "tp": 5 if bad else 0, "fp": 1, "fn": 2 if bad else 0,
                         "stats": [lum, 0.1, 0.02], "embedding": emb.tolist()})
    for i in range(40):
        e = np.zeros(512)
        e[0] = 1
        ref_rows.append({"id": f"v{i:02d}", "stats": [0.5 + rng.normal(0, 0.01), 0.1, 0.02], "embedding": e})
    ref = drift.fit_reference(ref_rows[:20], ref_rows[20:])
    (tmp_path / "scores.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "bundle.json").write_text(json.dumps(
        {"conditions": list(E.CONDITIONS), "categories": {"carpet": {"image_threshold": 0.5, "pixel_cutoff": 0.5,
                                                                      "drift": ref}}}))
    E.shift_report(tmp_path / "scores.jsonl", tmp_path / "bundle.json", tmp_path / "out")
    table = list(csv.DictReader(open(tmp_path / "out" / "shifts.csv")))
    assert [r["condition"] for r in table] == list(E.CONDITIONS)
    clean = table[0]
    assert float(clean["accuracy_delta"]) == 0 and float(clean["auc_delta"]) == 0
    bright = table[1]
    assert float(bright["alert_fraction"]) > float(clean["alert_fraction"])
    assert (tmp_path / "out" / "shift.png").stat().st_size > 10_000


def test_overlay_image_marks_truth_and_prediction():
    rgb = np.full((64, 64, 3), 100, np.uint8)
    mask = np.zeros((64, 64), bool)
    mask[10:20, 10:20] = True
    prob = np.zeros((256, 256), np.float32)
    prob[160:200, 160:200] = 0.9  # predicted region away from the true one
    out = E.overlay_image(rgb, mask, prob, 0.5)
    assert out.shape == (64, 128, 3) and out.dtype == np.uint8
    left, right = out[:, :64], out[:, 64:]
    assert (left == 100).all()  # untouched original on the left
    assert tuple(right[10, 15]) == (0, 255, 0)  # truth contour in green
    assert tuple(right[45, 45]) == (255, 0, 0)  # predicted region filled red
    assert tuple(right[30, 30]) == (100, 100, 100)  # elsewhere unchanged
